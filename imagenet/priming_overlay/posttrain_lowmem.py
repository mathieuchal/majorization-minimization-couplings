"""[L on H100] The official OT post-training (posttrain.py) with a two-phase generator backward, for memory.

backward_rollout is replaced by a version that generates x without graph, computes the matcher's loss and image
gradient dL/dx on a detached leaf, then regenerates x CHUNK samples at a time with graph and backpropagates dL/dx.
Objective, random streams (same draw order), batch, optimizer and schedule are unchanged; the parameter gradient is
the same up to BF16 rounding of the regenerated outputs, at the cost of one extra no-graph generator pass.

    torchrun ... posttrain_lowmem.py --config configs/posttrain/l160_fast.yaml --output OUT        # training
    torchrun ... posttrain_lowmem.py --benchmark --steps 10 -- --config ... --output OUT          # benchmark wrapper
"""
import os
import sys

import posttrain as P

CHUNK = int(os.environ.get('LOWMEM_CHUNK', 32))


def backward_rollout(model, matcher, reference, stream, batch, noise, sampling, *, noise_scale=1., amp=True):
    import torch
    from utils.collectives import sync_gradients
    labels = batch.generated_labels
    if len(noise) != len(labels) or noise.device != labels.device:
        raise ValueError('Noise and selected class labels must share batch size and device')
    classes, samples = matcher.cross.local_classes_per_step, matcher.cross.samples_per_class
    real = reference.fetch(batch.target_indices, batch.target_labels).to(labels.device, non_blocking=True)

    def generate(value, value_labels):
        with torch.autocast(value.device.type, dtype=torch.bfloat16, enabled=amp):
            return model.sample_images_with_grad(value, value_labels, sampling_args=dict(sampling)) * .5 + .5

    with torch.no_grad():
        negative_noise = torch.randn(len(labels), model.in_channels, model.input_size, model.input_size,
                                     device=labels.device, generator=stream.negative_noise_generator) * noise_scale
        x_prime = generate(negative_noise, labels).reshape(classes, samples, *noise.shape[1:])
        x = generate(noise, labels)
    x = x.detach().requires_grad_(True)
    y = real.reshape(classes, matcher.cross.real_references_per_class, *real.shape[1:])
    loss, metrics = matcher(x=x.reshape(classes, samples, *x.shape[1:]), x_prime=x_prime, y=y)
    loss.backward()
    image_grad = x.grad
    if image_grad is None:
        raise RuntimeError('posttrain_lowmem: the matcher produced no image gradient')
    del x, x_prime, y, real
    for start in range(0, len(noise), CHUNK):
        part = slice(start, start + CHUNK)
        generate(noise[part], labels[part]).backward(image_grad[part])
    sync_gradients(model.parameters(), reduction='sum')
    return loss.detach(), metrics


P.backward_rollout = backward_rollout

if __name__ == '__main__':
    argv = sys.argv[1:]
    if argv[:1] == ['--benchmark']:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts'))
        import benchmark_posttrain
        sys.argv = [sys.argv[0], *argv[1:]]
        raise SystemExit(benchmark_posttrain.main())
    raise SystemExit(P.main(argv))
