import runpy, sys
sys.path.insert(0, ".")
sys.argv = ["research.py"] + sys.argv[1:]
runpy.run_path("research_v2/research.py", run_name="__main__")
