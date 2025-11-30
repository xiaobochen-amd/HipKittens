import torch
import my_kernel

def test_correctness(M, N, K, scale=10.0):
    """Test correctness against PyTorch reference."""
    print(f"=== Correctness Test: M={M}, N={N}, K={K} ===")
    
    # Create test tensors
    # NT layout: C = A * B^T
    # A: [M, K], B: [N, K], C: [M, N]
    torch.manual_seed(42)
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda') / scale
    B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda') / scale
    C = torch.zeros(M, N, dtype=torch.bfloat16, device='cuda')
    
    # PyTorch reference: C_ref = A @ B^T
    C_ref = torch.mm(A, B.t())
    
    # Our kernel
    my_kernel.hgemm_nt(A, B, C)
    torch.cuda.synchronize()
    
    # Compare
    C_float = C.float()
    C_ref_float = C_ref.float()
    diff = (C_float - C_ref_float).abs()
    
    max_error = diff.max().item()
    mean_error = diff.mean().item()
    rel_error = (diff / (C_ref_float.abs() + 1e-6)).mean().item()
    
    print(f"  Max absolute error: {max_error:.6f}")
    print(f"  Mean absolute error: {mean_error:.6f}")
    print(f"  Mean relative error: {rel_error:.6f}")
    print(f"  C max value: {C_ref_float.abs().max().item():.4f}")
    
    # Check if passed
    threshold = 0.1  # bfloat16 has limited precision
    passed = max_error < threshold
    print(f"  Result: {'PASSED' if passed else 'FAILED'}")
    print()
    
    return passed


def test_performance(M, N, K, num_warmup=100, num_iters=100, scale=10.0):
    """Test performance."""
    print(f"=== Performance Test: M={M}, N={N}, K={K} ===")
    
    # Create test tensors
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda') / scale
    B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda') / scale
    C = torch.zeros(M, N, dtype=torch.bfloat16, device='cuda')
    
    # Calculate FLOPs: 2 * M * N * K (multiply-add)
    flops = 2 * M * N * K
    
    # CUDA events for timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    # --- PyTorch Reference ---
    print("  PyTorch (torch.mm):")
    for _ in range(num_warmup):
        C_ref = torch.mm(A, B.t())
    torch.cuda.synchronize()
    
    timings_ref = []
    for _ in range(num_iters):
        torch.cuda.synchronize()
        start_event.record()
        C_ref = torch.mm(A, B.t())
        end_event.record()
        torch.cuda.synchronize()
        timings_ref.append(start_event.elapsed_time(end_event))
    
    avg_time_ref = sum(timings_ref) / len(timings_ref)
    tflops_ref = flops / (avg_time_ref * 1e9)
    print(f"    Avg time: {avg_time_ref:.4f} ms")
    print(f"    Performance: {tflops_ref:.2f} TFLOPS")
    
    # --- Our Kernel ---
    print("  my_kernel.hgemm_nt:")
    for _ in range(num_warmup):
        my_kernel.hgemm_nt(A, B, C)
    torch.cuda.synchronize()
    
    timings_kernel = []
    for _ in range(num_iters):
        torch.cuda.synchronize()
        start_event.record()
        my_kernel.hgemm_nt(A, B, C)
        end_event.record()
        torch.cuda.synchronize()
        timings_kernel.append(start_event.elapsed_time(end_event))
    
    avg_time_kernel = sum(timings_kernel) / len(timings_kernel)
    tflops_kernel = flops / (avg_time_kernel * 1e9)
    print(f"    Avg time: {avg_time_kernel:.4f} ms")
    print(f"    Performance: {tflops_kernel:.2f} TFLOPS")
    
    # Speedup
    speedup = avg_time_ref / avg_time_kernel
    print(f"  Speedup vs PyTorch: {speedup:.2f}x")
    print()
    
    return avg_time_kernel, tflops_kernel


def main():
    print("=" * 60)
    print("Testing my_kernel HGEMM (NT layout: C = A * B^T)")
    print("=" * 60)
    print()
    
    # Test sizes (must be divisible by BLOCK_SIZE=256 for M,N and K_STEP=64 for K)
    # Correctness test sizes - more comprehensive
    correctness_sizes = [
        # Minimal cases
        (256, 256, 64),       # Minimum size
        (256, 256, 128),      # Minimum M,N with larger K
        (256, 256, 256),      # All equal minimum
        
        # Non-square cases (testing M != N)
        (512, 256, 64),       # M > N
        (256, 512, 64),       # M < N
        (512, 256, 128),      # M > N, larger K
        (256, 512, 128),      # M < N, larger K
        (1024, 256, 64),      # Large M, small N
        (256, 1024, 64),      # Small M, large N
        
        # Various K dimensions
        (512, 512, 64),       # Small K
        (512, 512, 128),      # Medium K
        (512, 512, 256),      # Larger K
        (512, 512, 512),      # K equals M,N
        (512, 512, 1024),     # K > M,N
        
        # Medium sizes
        (1024, 1024, 256),
        (1024, 1024, 512),
        (1024, 1024, 1024),
        (2048, 2048, 512),
        
        # Asymmetric medium sizes
        (1024, 512, 256),
        (512, 1024, 256),
        (2048, 512, 128),
        (512, 2048, 128),
        
        # Larger sizes
        (2048, 2048, 2048),
        (4096, 4096, 1024),
        (4096, 4096, 4096),
    ]
    
    # Performance test sizes (larger matrices)
    perf_sizes = [
        (4096, 4096, 4096),
        (8192, 8192, 8192),
    ]
    
    # Correctness tests
    print("=" * 60)
    print("CORRECTNESS TESTS")
    print("=" * 60)
    all_passed = True
    passed_count = 0
    failed_count = 0
    for M, N, K in correctness_sizes:
        passed = test_correctness(M, N, K)
        if passed:
            passed_count += 1
        else:
            failed_count += 1
        all_passed = all_passed and passed
    
    print("=" * 60)
    print(f"SUMMARY: {passed_count}/{len(correctness_sizes)} tests PASSED, {failed_count} FAILED")
    if all_passed:
        print("All correctness tests PASSED!\n")
    else:
        print("Some correctness tests FAILED!\n")
    print("=" * 60)
    
    # Performance tests
    print()
    print("=" * 60)
    print("PERFORMANCE TESTS")
    print("=" * 60)
    for M, N, K in perf_sizes:
        try:
            test_performance(M, N, K)
        except Exception as e:
            print(f"  Skipped M={M}, N={N}, K={K}: {e}\n")
    
    print("Done!")


if __name__ == "__main__":
    main()
