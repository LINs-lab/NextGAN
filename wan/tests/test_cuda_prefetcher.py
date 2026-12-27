import unittest
from collections import UserList, deque
from unittest import mock

import torch

from third_party.imaginaire.utils.misc import CUDAPrefetcher, record_stream


class CUDAPrefetcherTest(unittest.TestCase):
    def test_nested_batch_registers_only_cuda_storage(self):
        # Exercise containers without CUDA, including metadata and CPU leaves.
        for sequence in (list, tuple, UserList, deque):
            with self.subTest(sequence=sequence.__name__):
                gpu = mock.Mock(spec=torch.Tensor, is_cuda=True)
                cpu = mock.Mock(spec=torch.Tensor, is_cuda=False)
                stream = object()
                batch = {"nested": sequence([gpu, (cpu, None, "prompt", b"metadata")])}
                record_stream(batch, stream)
                gpu.record_stream.assert_called_once_with(stream)
                cpu.record_stream.assert_not_called()

    def test_cpu_fallback_preserves_order_and_values(self) -> None:
        batches = [
            {"x": torch.tensor([1, 2])},
            {"x": torch.tensor([3, 4])},
            {"x": torch.tensor([5, 6])},
        ]
        actual = [batch["x"].tolist() for batch in CUDAPrefetcher(batches, device="cpu")]
        self.assertEqual(actual, [[1, 2], [3, 4], [5, 6]])

    def test_cpu_fallback_handles_empty_iterable(self) -> None:
        self.assertEqual(list(CUDAPrefetcher([], device="cpu")), [])

    def test_cuda_request_falls_back_without_cuda(self) -> None:
        if torch.cuda.is_available():
            self.skipTest("CUDA fallback is only exercised on CPU hosts")
        batch = {"x": torch.tensor([7])}
        self.assertEqual(next(CUDAPrefetcher([batch]))["x"].item(), 7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_prefetcher_returns_cuda_batches_in_order(self) -> None:
        batches = [{"x": torch.tensor([index], pin_memory=True)} for index in range(3)]
        prefetched = list(CUDAPrefetcher(batches))
        actual = [batch["x"].item() for batch in prefetched]
        self.assertEqual(actual, [0, 1, 2])
        self.assertTrue(all(batch["x"].device.type == "cuda" for batch in prefetched))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_delayed_consumer_survives_prefetch_storage_reuse(self):
        # Release input references before kernels consume them, while the
        # producer allocates equally sized batches on a different stream.
        size = 65536
        containers = (list, tuple, UserList, deque)
        batches = (
            {"x": containers[i % len(containers)]([torch.full((size,), float(i), pin_memory=True)])}
            for i in range(24)
        )
        consumer = torch.cuda.Stream()
        results = []
        with torch.cuda.stream(consumer):
            for batch in CUDAPrefetcher(batches):
                torch.cuda._sleep(2000000)
                results.append(batch["x"][0].sum())
                del batch
        consumer.synchronize()
        torch.testing.assert_close(
            torch.stack(results).cpu(), torch.arange(24, dtype=torch.float32) * size,
            rtol=0, atol=0,
        )


if __name__ == "__main__":
    unittest.main()
