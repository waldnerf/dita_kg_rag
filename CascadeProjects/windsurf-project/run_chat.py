"""
Complete launcher for the DITA Knowledge Graph RAG System
Includes preprocessing pipeline and chat interface
"""

import subprocess
import sys
import os
import argparse
from pathlib import Path

def run_preprocessing():
    """Run the preprocessing pipeline"""
    print("🚀 Running DITA preprocessing pipeline...")
    
    try:
        result = subprocess.run([
            sys.executable, "preprocess_pipeline.py",
            "--source", "./examples/dita_demo_content",
            "--output", "./output"
        ], cwd=Path(__file__).parent)
        
        if result.returncode == 0:
            print("✅ Preprocessing completed successfully!")
            return True
        else:
            print("❌ Preprocessing failed!")
            return False
            
    except Exception as e:
        print(f"Error running preprocessing: {e}")
        return False

def run_chat_interface():
    """Launch the Streamlit chat interface"""
    print("💬 Launching Streamlit chat interface...")
    
    # Get the directory of this script
    script_dir = Path(__file__).parent
    
    # Set environment variables
    env = os.environ.copy()
    
    # Add the current directory to Python path
    env['PYTHONPATH'] = str(script_dir) + os.pathsep + env.get('PYTHONPATH', '')
    
    # Launch Streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(script_dir / "streamlit_chat.py"),
            "--server.port", "8501",
            "--server.address", "localhost"
        ], env=env, cwd=script_dir)
    except KeyboardInterrupt:
        print("\nChat interface stopped by user")
    except Exception as e:
        print(f"Error launching chat interface: {e}")
        print("Make sure you have installed all requirements: pip install -r requirements.txt")

def main():
    """Main launcher function"""
    parser = argparse.ArgumentParser(description="DITA Knowledge Graph RAG System Launcher")
    parser.add_argument("--preprocess-only", action="store_true",
                       help="Run only the preprocessing pipeline")
    parser.add_argument("--chat-only", action="store_true",
                       help="Launch only the chat interface")
    parser.add_argument("--full", action="store_true", default=True,
                       help="Run preprocessing then launch chat interface")
    
    args = parser.parse_args()
    
    print("🎯 DITA Knowledge Graph RAG System")
    print("=" * 40)
    
    success = True
    
    if args.preprocess_only:
        success = run_preprocessing()
    elif args.chat_only:
        run_chat_interface()
    elif args.full:
        # Run preprocessing first
        if run_preprocessing():
            print("\n" + "=" * 40)
            run_chat_interface()
        else:
            print("❌ Cannot launch chat interface due to preprocessing failure")
            success = False
    else:
        # Default: full pipeline
        if run_preprocessing():
            print("\n" + "=" * 40)
            run_chat_interface()
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
