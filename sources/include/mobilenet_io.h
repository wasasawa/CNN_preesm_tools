#ifndef MOBILENET_IO_H
#define MOBILENET_IO_H

/*
 * Superseded by load_input.h and output.h.
 *
 * This pair was written for the MobileNetV2 graphs, but the .pi asks for
 * `Code/include/load_input.h` and `Code/include/output.h` by name, for every
 * model, and the actors are not MobileNet-specific — the size comes from the
 * .pi and nothing else was ever model-dependent.  So the bodies moved to
 * sources/src/pisdf_io.c, generalised to every element type the graphs use,
 * and mobilenet_io.c is gone: two definitions of load_cifar_image() in one
 * build is a duplicate symbol at link time.
 *
 * This header stays so an existing include keeps working.  New code should
 * include load_input.h / output.h directly.
 *
 * Renamed along the way:
 *     mobilenet_io_inference_count()  ->  pisdf_io_inference_count()
 *     mobilenet_io_reset()            ->  pisdf_io_reset()
 *     -DMOBILENET_IO_ZEROS            ->  -DPISDF_IO_ZEROS
 *     -DMOBILENET_NUM_CLASSES=n       ->  -DPISDF_NUM_CLASSES=n
 *     -DMOBILENET_IO_QUIET            ->  -DPISDF_IO_QUIET
 */

#include "load_input.h"
#include "output.h"

#endif /* MOBILENET_IO_H */
