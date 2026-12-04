"""Keep Blender's native importer and exporter outside the CUDA worker process."""

import atexit
import faulthandler
import logging
import multiprocessing
import random

LOG = logging.getLogger(__name__)


def serve(connection):
    faulthandler.enable()
    import numpy as np
    from src.rig_package.parser.bpy import BpyParser, clean_bpy, transfer_rigging

    with connection:
        while True:
            try:
                operation, args = connection.recv()
            except EOFError:
                break

            try:
                if operation == "load":
                    result = BpyParser.load(args[0])
                else:
                    source, path, rig, preserve_materials, seed = args
                    random.seed(seed)
                    np.random.seed(seed)
                    if preserve_materials:
                        transfer_rigging(
                            source_asset=rig, target_path=source, export_path=path, group_per_vertex=4
                        )
                    else:
                        BpyParser.export(rig, filepath=path, group_per_vertex=4)
                    result = None
                connection.send((True, result))
            except Exception as exc:
                LOG.exception("Blender %s failed", operation)
                connection.send((False, str(exc)))
            finally:
                clean_bpy()


class BlenderIO:
    def __init__(self):
        self._process = None
        self._connection = None
        atexit.register(self.close)

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._process is not None:
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)
                if self._process.is_alive():
                    self._process.kill()
            self._process.join()
            self._process.close()
            self._process = None

    def request(self, operation, *args):
        if self._process is None or not self._process.is_alive():
            self.close()
            context = multiprocessing.get_context("spawn")
            parent, child = context.Pipe()
            process = context.Process(target=serve, args=(child,), daemon=True)
            try:
                process.start()
            except Exception:
                parent.close()
                raise
            finally:
                child.close()
            self._connection = parent
            self._process = process

        try:
            self._connection.send((operation, args))
            if not self._connection.poll(90):
                raise TimeoutError(f"Blender {operation} timed out.")
            ok, value = self._connection.recv()
        except (EOFError, OSError, TimeoutError) as exc:
            self.close()
            raise RuntimeError(f"Blender could not finish {operation}.") from exc
        if not ok:
            raise RuntimeError(f"Blender {operation} failed: {value}")
        return value
