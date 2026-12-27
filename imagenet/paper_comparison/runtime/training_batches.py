"""Read successive minibatches while preserving distributed epoch shuffles."""


def next_training_batch(data_iter, dataloader, sampler, epoch):
    try:
        images, labels = next(data_iter)
    except StopIteration:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)
        data_iter = iter(dataloader)
        images, labels = next(data_iter)
    return images, labels, data_iter, epoch
