"""Stand-in for the package, to run the scripts: PYTHONPATH=<this folder>, in the root of base."""
from model import *
from wings import *
from library import Library, RecordError
import model
model_file = model.__file__

if __name__ == "__main__":
    import library
    library.main()
