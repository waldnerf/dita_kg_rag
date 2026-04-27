"""
Download DITA Demo Content from GitHub Repository
Fetches Thunderbird keys DITA content for testing the pipeline
"""

import requests
import os
import sys
from pathlib import Path
from urllib.parse import urljoin
import json
import time
from typing import List, Dict

class DitaDemoDownloader:
    """Downloads DITA demo content from GitHub"""
    
    def __init__(self, repo_url: str = "https://github.com/gnostyx/dita-demo-content-collection"):
        self.repo_url = repo_url
        self.api_base = "https://api.github.com/repos/gnostyx/dita-demo-content-collection"
        self.raw_base = "https://raw.githubusercontent.com/gnostyx/dita-demo-content-collection/master"
        self.session = requests.Session()
        
    def get_directory_contents(self, path: str) -> List[Dict]:
        """Get contents of a directory from GitHub API"""
        url = f"{self.api_base}/contents/{path}"
        response = self.session.get(url)
        
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Error fetching {path}: {response.status_code}")
            return []
    
    def download_file(self, github_path: str, local_path: Path):
        """Download a single file from GitHub"""
        raw_url = f"{self.raw_base}/{github_path}"
        
        try:
            response = self.session.get(raw_url)
            if response.status_code == 200:
                # Ensure parent directory exists
                local_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(local_path, 'w', encoding='utf-8') as f:
                    f.write(response.text)
                print(f"Downloaded: {local_path}")
                return True
            else:
                print(f"Failed to download {github_path}: {response.status_code}")
                return False
        except Exception as e:
            print(f"Error downloading {github_path}: {e}")
            return False
    
    def download_directory(self, github_path: str, local_dir: Path):
        """Recursively download a directory from GitHub"""
        print(f"Downloading directory: {github_path}")
        
        contents = self.get_directory_contents(github_path)
        
        if not contents:
            print(f"No contents found for {github_path}")
            return
        
        for item in contents:
            if item['type'] == 'file':
                local_file_path = local_dir / item['name']
                self.download_file(item['path'], local_file_path)
                time.sleep(0.1)  # Rate limiting
                
            elif item['type'] == 'dir':
                local_subdir = local_dir / item['name']
                self.download_directory(item['path'], local_subdir)
    
    def download_thunderbird_demo(self, target_dir: Path):
        """Download the Thunderbird keys demo content"""
        print("🚀 Starting download of DITA demo content...")
        
        # Create target directory
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # Main demo directory
        demo_path = "Thunderbird-keys-resonly-every-topic"
        
        # Get contents of the demo directory
        demo_contents = self.get_directory_contents(demo_path)
        
        if not demo_contents:
            print("Failed to get demo directory contents")
            return False
        
        print(f"Found {len(demo_contents)} items in demo directory")
        
        # Download each item
        for item in demo_contents:
            if item['type'] == 'file':
                local_path = target_dir / item['name']
                self.download_file(item['path'], local_path)
            elif item['type'] == 'dir':
                local_subdir = target_dir / item['name']
                self.download_directory(item['path'], local_subdir)
            
            # Rate limiting to avoid GitHub API limits
            time.sleep(0.2)
        
        print(f"✅ Demo content downloaded to: {target_dir}")
        return True
    
    def create_sample_subset(self, source_dir: Path, target_dir: Path, max_files: int = 20):
        """Create a smaller subset for quick testing"""
        print(f"Creating sample subset (max {max_files} files)...")
        
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all DITA files
        dita_files = list(source_dir.rglob("*.dita")) + list(source_dir.rglob("*.ditamap"))
        
        if len(dita_files) <= max_files:
            # Copy all files if under limit
            for file_path in dita_files:
                relative_path = file_path.relative_to(source_dir)
                target_path = target_dir / relative_path
                target_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Copy file content
                with open(file_path, 'r', encoding='utf-8') as src:
                    content = src.read()
                with open(target_path, 'w', encoding='utf-8') as dst:
                    dst.write(content)
        else:
            # Select a representative sample
            selected_files = dita_files[:max_files]
            
            for file_path in selected_files:
                relative_path = file_path.relative_to(source_dir)
                target_path = target_dir / relative_path
                target_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(file_path, 'r', encoding='utf-8') as src:
                    content = src.read()
                with open(target_path, 'w', encoding='utf-8') as dst:
                    dst.write(content)
        
        print(f"✅ Sample subset created with {len(list(target_dir.rglob('*.dita')))} DITA files")

def main():
    """Main download function"""
    # Determine paths
    script_dir = Path(__file__).parent
    download_dir = script_dir / "examples" / "dita_demo_content"
    sample_dir = script_dir / "examples" / "dita_sample"
    
    print("DITA Demo Content Downloader")
    print("=" * 40)
    
    # Initialize downloader
    downloader = DitaDemoDownloader()
    
    # Download full demo content
    success = downloader.download_thunderbird_demo(download_dir)
    
    if success:
        # Create sample subset for quick testing
        downloader.create_sample_subset(download_dir, sample_dir, max_files=15)
        
        # Print statistics
        print("\n📊 Download Statistics:")
        print(f"Full demo directory: {download_dir}")
        
        # Count files
        dita_files = list(download_dir.rglob("*.dita"))
        ditamap_files = list(download_dir.rglob("*.ditamap"))
        
        print(f"DITA topics: {len(dita_files)}")
        print(f"DITA maps: {len(ditamap_files)}")
        print(f"Sample directory: {sample_dir}")
        
        sample_dita = list(sample_dir.rglob("*.dita"))
        sample_maps = list(sample_dir.rglob("*.ditamap"))
        print(f"Sample topics: {len(sample_dita)}")
        print(f"Sample maps: {len(sample_maps)}")
        
        # Show some example files
        print("\n📄 Example DITA files:")
        for i, file_path in enumerate(dita_files[:5]):
            print(f"  {i+1}. {file_path.relative_to(download_dir)}")
        
        print("\n🗺️ Example DITA maps:")
        for i, file_path in enumerate(ditamap_files[:3]):
            print(f"  {i+1}. {file_path.relative_to(download_dir)}")
        
        print("\n✅ Download completed successfully!")
        print(f"You can now use the demo content in:")
        print(f"  Full set: {download_dir}")
        print(f"  Sample set: {sample_dir}")
        
    else:
        print("❌ Download failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
