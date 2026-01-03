import os
import time
from modules.rag_engine import RAGEngine

# CONFIGURATION
# 1. Point to your data folder
PDF_PATH = "data/" 
# 2. Point to your model file (Ensure name matches EXACTLY)
MODEL_PATH = "models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"

def main():
    print("\n=== SYSTEM BOOT: BENGALI AGRI-ADVISOR ===")
    
    # Check if files exist before starting
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at: {MODEL_PATH}")
        return

    # Initialize Engine
    try:
        rag = RAGEngine(PDF_PATH, MODEL_PATH)
    except Exception as e:
        print(f"[CRITICAL ERROR] Failed to start: {e}")
        return
        
    print("\n>>> System Ready! Ask a question in Bengali.")
    print(">>> Type 'exit' to quit.\n")

    while True:
        user_input = input("Question (Bangla): ").strip()
        
        if user_input.lower() == "exit":
            break
            
        if user_input:
            print("... Thinking ...")
            start = time.time()
            answer = rag.query(user_input)
            end = time.time()
            
            print("-" * 50)
            print(f"Advisor ({round(end-start, 2)}s):")
            print(answer)
            print("-" * 50)

if __name__ == "__main__":
    main()