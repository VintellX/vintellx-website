## 1. Introduction

Ask anyone what happens to a vanishing gradient and they'll tell you it gets smaller and smaller until it's basically zero, and the layer stops learning. Sad, but at least it's quiet.

Except there's a strange neighbourhood right before zero. Numbers that live there are still not zero, still perfectly legal floats, and on my test machine doing math with them was **roughly 100 times slower** (I measured anything from 60x to 150x, more on that in section 3). Your gradient isn't dead yet. It's just taking forever to die.

These are called **subnormal** (or denormal) floats. In this blog we'll see what they are, measure how slow they get, catch them hiding inside [TensedNet](https://github.com/tensednet/tensednet)'s backward pass, and then fix it. The fix has a catch, of course.

## 2. A Quick Refresher on Floats

### 2.1. The normal ones

A `float` is 32 bits: 1 sign bit \( s \), 8 exponent bits \( e \) and 23 fraction bits \( f \). For most numbers, the value is

$$ x = (-1)^s \times 1.f \times 2^{e - 127} $$

That leading `1.` is free. It's never stored, everyone just agrees it's there. The smallest exponent a normal number can use is \( e = 1 \), so the smallest normal float is

$$ 2^{-126} \approx 1.18 \times 10^{-38} $$

### 2.2. The weird ones

So what's below that? Without anything special, the next stop would be zero, leaving a big hole between \( 2^{-126} \) and \( 0 \). To fill it, IEEE 754 says: when \( e = 0 \), drop the free `1.` and read the number as

$$ x = (-1)^s \times 0.f \times 2^{-126} $$

Now the numbers fade out gradually, all the way down to \( 2^{-149} \approx 1.4 \times 10^{-45} \), giving up one bit of precision at a time.

```
0        2^-149                 2^-126                        1
|----------|----------------------|----------------- ... ------|
 zero        subnormal (slow)        normal (fast)          (not to scale, obviously)
```

Great for math. Not so great for your CPU, because many chips (x86 ones especially) don't have a fast path for these. A subnormal number sends the operation down a much slower special-case route. We'll measure exactly how much slower in a moment.

### 2.3. How do gradients get there?

By multiplying small things, which is what backprop does for a living. In the [LSTM blog](/blog/lstm-math) we saw that the gradient along the cell state gets multiplied by the forget gate at every step. Say that gate sits at \( 0.5 \). Then after \( k \) steps the gradient is \( 0.5^k \) of what it was, and after 127 steps it's subnormal.

Let's not take my word for it. Here's the same thing in TensedNet, halving a number 160 times and asking the nodes what gradient they received:

```cpp
#include "tensednet/tensor.h"
#include <cmath>
#include <cstdio>
#include <vector>
using tensednet::Tensor;
int main() {
    Tensor x({1.0f}, {1}, true);
    Tensor half = Tensor::from_scalar(0.5f);
    std::vector<Tensor> h{x};
    for (int i = 0; i < 160; ++i) h.push_back(h.back() * half);
    h.back().sum().backward();
    for (int k : {1, 100, 126, 127, 140, 149, 150}) {
        float g = h[160 - k].grad()[0];
        const char* kind = g == 0.0f ? "zero" : std::fpclassify(g) == FP_SUBNORMAL ? "subnormal" : "normal";
        std::printf("%3d steps back : %-13g %s\n", k, g, kind);
    }
}
```

```
  1 steps back : 0.5           normal
100 steps back : 7.88861e-31   normal
126 steps back : 1.17549e-38   normal
127 steps back : 5.87747e-39   subnormal
140 steps back : 7.17465e-43   subnormal
149 steps back : 1.4013e-45    subnormal
150 steps back : 0             zero
```

So there's a window of 23 steps where the gradient is neither healthy nor gone. `:?` And with thousands of values per tensor, a lot of them can be stuck in that window together.

## 3. How Slow is Slow?

Same loop, same instructions, same number of multiplications. The only thing that changes is how big the numbers are.

A heads up before you run it: this code uses x86 only headers and GCC style inline asm. On an Apple Silicon Mac or another ARM machine it won't compile as is, and those chips may show a much smaller slowdown (or none), so a fast result there is not a bug in the experiment, just a different CPU.

```cpp
// same loop, same instructions, only the size of the numbers changes
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <xmmintrin.h>
#include <pmmintrin.h>

static double run_once(float value) {
    std::vector<float> a(4096, value), out(4096);
    volatile float half = 0.5f;
    float h = half;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 20000; ++r) {
        for (size_t i = 0; i < a.size(); ++i) out[i] = a[i] * h;
        asm volatile("" : : "r"(out.data()) : "memory"); // don't you dare optimize this away
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// timings on a shared machine are noisy, so keep the best of 5
static double run(float value) {
    double best = run_once(value);
    for (int i = 0; i < 4; ++i) best = std::min(best, run_once(value));
    return best;
}

int main() {
    std::printf("normal    (1e-30) : %8.1f ms\n", run(1e-30f));
    std::printf("subnormal (1e-40) : %8.1f ms\n", run(1e-40f));
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    std::printf("subnormal + FTZ/DAZ : %6.1f ms\n", run(1e-40f));
}
```

```bash
g++ -std=c++17 -O2 bench.cpp -o bench
./bench
```

```
normal    (1e-30) :      9.9 ms
subnormal (1e-40) :    857.6 ms
subnormal + FTZ/DAZ :   11.2 ms
```

From 9.9 ms to 858 ms. Nothing in the code changed, only the exponent of the input. (Ignore the third line for now, that's a spoiler.)

**A word about these numbers.** Timings on a shared virtual machine are noisy, so the code keeps the best of 5 runs. Even then, when I reran it the ratio wandered between about 60x and 150x. So read the result as "around 100x" and not "87x". Also, whichever case runs first pays for cold caches, which is one more reason to repeat a benchmark instead of trusting one run.

All numbers in this blog are from a single core of a virtualized Intel Xeon with g++ 13.3. Your CPU will give different ones, so run it yourself.

## 4. Catching It in TensedNet

### 4.1. A network with a dimmer switch

To see this in a real backward pass, I wanted two runs that are identical in every way except the size of the gradients. So here's a small 8 layer network, and the loss gets multiplied by a `scale` at the very end. The forward pass through the layers is exactly the same for both, only the gradients coming back are different.

Yes, `1e-35` is forced. It's a lab experiment, we're putting the gradients in the danger zone on purpose. In real life you wouldn't get there with a tiny multiplier, you'd get there through depth or time, like the 127 halvings in section 2.3.

```cpp
#include "tensednet/tensor.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <xmmintrin.h>
#include <pmmintrin.h>
using tensednet::Tensor;
static void run(const char* name, float scale) {
    std::vector<Tensor> W;
    for (int l = 0; l < 8; ++l) W.emplace_back(std::vector<float>(128 * 128, 1.0f / 128), std::vector<int64_t>{128, 128}, true);
    Tensor x(std::vector<float>(64 * 128, 1.0f), {64, 128});
    Tensor s = Tensor::from_scalar(scale);
    double ms = 0; float loss_value = 0;
    for (int it = 0; it < 20; ++it) {
        for (auto& w : W) w.zero_grad();
        Tensor h = x;
        for (auto& w : W) h = h.matmul(w).relu();
        Tensor loss = (h * s).mean();
        auto t0 = std::chrono::steady_clock::now();
        loss.backward();
        auto t1 = std::chrono::steady_clock::now();
        ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        loss_value = loss.data()[0];
    }
    int64_t sub = 0, total = 0;
    for (auto& w : W) for (float g : w.grad()) { sub += std::fpclassify(g) == FP_SUBNORMAL; ++total; }
    std::printf("%-18s backward %7.1f ms/it | loss %-10g | grad[0] %-11g | subnormal weight grads %lld/%lld\n",
                name, ms / 20, loss_value, W[0].grad()[0], (long long)sub, (long long)total);
}
int main(int argc, char** argv) {
    if (argc > 1) {
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
        std::puts("--- FTZ + DAZ on ---");
    }
    run("scale = 1", 1.0f);
    run("scale = 1e-35", 1e-35f);
}
```

From the TensedNet repo root:

```bash
g++ -std=c++17 -O2 -Icore/include deep.cpp core/src/tensor.cpp -o deep
./deep
```

```
scale = 1          backward     8.5 ms/it | loss 1          | grad[0] 0.0078125   | subnormal weight grads 0/131072
scale = 1e-35      backward   632.3 ms/it | loss 9.99926e-36 | grad[0] 7.8129e-38  | subnormal weight grads 0/131072
```

The backward pass got about **74 times slower**. (That's less than the micro benchmark, which is nothing but multiplications. My guess is that backward also does work that doesn't care about the size of the numbers, like relu masks and memory allocation, but I haven't profiled it.) But look at the last column. Zero subnormal weight gradients, out of 131072. `grad[0]` is `7.8e-38`, which is tiny but still normal.

So who's slowing us down?

### 4.2. They're hiding in the middle

Weight gradients are what we usually print when debugging. But backward also computes the gradient of every **intermediate** tensor, and we never look at those. So let's look, with a one layer version of the same thing:

```cpp
Tensor h = x.matmul(W).relu();
Tensor loss = (h * Tensor::from_scalar(1e-35f)).mean();
loss.backward();
// then count std::fpclassify(g) == FP_SUBNORMAL in h.grad() and W.grad()
```

```
grad of activations    subnormal   8192 / 8192    zero 0
grad of weights        subnormal      0 / 16384   zero 0
```

**Every single** activation gradient is subnormal. The math explains why. The mean spreads the gradient over \( 64 \times 128 = 8192 \) elements, so each activation gets

$$ \frac{\partial L}{\partial h_{ij}} = \frac{10^{-35}}{8192} \approx 1.2 \times 10^{-39} $$

which is under \( 1.18 \times 10^{-38} \). Then the weight gradient is \( x^\top \frac{\partial L}{\partial h} \) (the rule from the [autograd blog](/blog/autograd-math)), and since \( x \) is all ones, it adds up 64 of these:

$$ \frac{\partial L}{\partial W_{jk}} = 64 \times 1.2 \times 10^{-39} \approx 7.8 \times 10^{-38} $$

Back in normal territory. The slow numbers do their damage in the middle and then leave no fingerprints on the weights. Sneaky.

### 4.3. Check it yourself from Python

TensedNet is on PyPI now, so you can run the same check without compiling anything. `pip install tensednet`, then:

```python
import time
import numpy as np
import tensednet as tn

tiny = np.finfo(np.float32).tiny            # smallest normal float, 1.18e-38

def count_subnormals(g):
    return int(np.count_nonzero((g != 0) & (np.abs(g) < tiny)))

# one layer, same as the C++ experiment
W = tn.Tensor(np.full((128, 128), 1 / 128, dtype=np.float32), requires_grad=True)
x = tn.Tensor(np.ones((64, 128), dtype=np.float32))

h = (x @ W).relu()
loss = (h * tn.Tensor([1e-35])).mean()
loss.backward()

print("activation grads:", count_subnormals(h.grad), "/", h.grad.size)
print("weight grads    :", count_subnormals(W.grad), "/", W.grad.size)

# and the 8 layer version, timing only backward
def backward_ms(scale, iters=20):
    Ws = [tn.Tensor(np.full((128, 128), 1 / 128, dtype=np.float32), requires_grad=True) for _ in range(8)]
    s, total = tn.Tensor([scale]), 0.0
    for _ in range(iters):
        for w in Ws: w.zero_grad()
        h = x
        for w in Ws: h = (h @ w).relu()
        loss = (h * s).mean()
        t0 = time.perf_counter(); loss.backward(); total += time.perf_counter() - t0
    return total / iters * 1000

print(f"scale = 1     : {backward_ms(1.0):7.1f} ms per backward")
print(f"scale = 1e-35 : {backward_ms(1e-35):7.1f} ms per backward")
```

```
activation grads: 8192 / 8192
weight grads    : 0 / 16384
scale = 1     :     3.8 ms per backward
scale = 1e-35 :   162.6 ms per backward
```

Same story: all 8192 activation gradients are subnormal and none of the weight gradients are. The pip wheel is compiled differently from my `g++ -O2` experiment, so the milliseconds (and the ratio, roughly 39 to 49x in my runs) are different, but the slowdown is just as real.

## 5. The Fix (and the Catch)

### 5.1. Flush them to zero

x86 has two switches for this in a register called `MXCSR`:

- **FTZ** (flush to zero): if a result would be subnormal, write zero instead.
- **DAZ** (denormals are zero): if an input is subnormal, treat it as zero.

That's the two lines you saw above:

```cpp
_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
```

Running `./deep ftz`:

```
--- FTZ + DAZ on ---
scale = 1          backward     8.7 ms/it | loss 1          | grad[0] 0.0078125   | subnormal weight grads 0/131072
scale = 1e-35      backward     8.7 ms/it | loss 9.99926e-36 | grad[0] 0           | subnormal weight grads 0/131072
```

Fast again! Now look at `grad[0]`.

### 5.2. The catch

It's `0`. It used to be `7.8e-38`, a perfectly **normal** float. We didn't flush that number, we flushed the activation gradients it was made from, and in the one layer check all 16384 weight gradients turn into zero with them.

Does it matter here? Not really. An update of size \( 10^{-38} \) can't move a weight of \( \frac{1}{128} \) at all, float doesn't have the precision for it. But "it only rounds away tiny numbers" is not quite the whole story, and you should know that before flipping the switch.

### 5.3. Or keep them out of the danger zone

The other option is to not go there in the first place: multiply the loss by a big number \( S \), run backward, and divide \( S \) back out in the optimizer step.

```cpp
(loss * Tensor::from_scalar(S)).backward();
// and step with lr / S instead of lr
```

This is called **loss scaling**. It keeps the information and the speed: on our 8 layer network with \( S = 10^{30} \), backward drops from about 632 ms back to 9.3 ms, and `grad[0]` comes out as `7.8125e-08`, which divided by \( S \) is our original `7.8e-38`.

People use it in 16-bit training too, for a related but different reason: there the tiny gradients don't get slow, they underflow to zero and the information is simply lost. Either way, you have to pick \( S \): too small does nothing, too big and your large gradients overflow. (And the `lr / S` shortcut is for plain SGD. With fancier optimizers you'd divide the gradients by \( S \) before the optimizer sees them.)

### 5.4. Doesn't -ffast-math do this for me?

Sometimes, and that's the annoying part. If I build `deep.cpp` as an executable with `-ffast-math`, the scaled run takes 9.0 ms and `grad[0]` is `0`, without me writing any of those two lines. The compiler added startup code that flips the switches.

But a Python extension is a **shared library**, and since GCC 13, `-ffast-math` [no longer adds that startup code to shared libraries](https://gcc.gnu.org/pipermail/gcc-patches/2023-January/610756.html). I checked by building a tiny `.so` with it, loading it from Python and reading `MXCSR`: both switches were off.

That's a good change, honestly. These switches belong to the whole thread, so a library flipping them on import would silently change the math of everything else running there.

## 6. Takeaways

1. **Vanishing is not the same as gone.** Between `1.18e-38` and `1.4e-45` your gradients are alive and very slow.
2. **Printing weight gradients is not enough.** In our experiment they looked fine while every activation gradient was subnormal.
3. **FTZ/DAZ is fast, but it changes answers.** Usually in ways that don't matter, which is not the same as never.
4. **If training gets slower as it goes on, count your subnormals.** `std::fpclassify` (or a NumPy one liner) is all you need.
5. **Measure on your own CPU.** How bad the slowdown is depends a lot on the processor, and some chips barely notice.

A good next step for TensedNet would be a debug flag that counts subnormals in every `grad_storage` during `backward()`, so they can't hide anymore.

Thanks for reading till the end, you absolute legend!<br>Your gradients made it all the way back without being flushed. `(•̀ᴗ•́)و`<br>Until next time, happy learning!
