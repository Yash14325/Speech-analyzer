# test_llm_step5.py

from llm1.local_llm import get_llm

if __name__ == "__main__":
    print(get_llm().invoke("Give a short confidence evaluation"))
