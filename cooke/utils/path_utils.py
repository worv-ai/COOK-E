import errno
import os
import shutil

PACKAGE_PATH = os.path.dirname(os.path.abspath(__file__))
ASSET_PATH = os.path.join(PACKAGE_PATH, "../../assets")


def link_or_copy(src, dst):
    """Hard-link ``src`` to ``dst`` like os.link (FileExistsError when ``dst`` exists). When the two are on different
    disks (EXDEV), ``dst`` becomes a copy instead, made next to it and linked into place, so a reader never sees a
    partial file."""
    try:
        os.link(src, dst)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        temporary = f"{dst}.{os.getpid()}.copy"
        shutil.copyfile(src, temporary)
        try:
            os.link(temporary, dst)
        finally:
            os.unlink(temporary)
