import os
import tarfile
import urllib.request

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../dataset'))

download_url = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
download_path = os.path.join(base_dir, "cifar10c.tar")
unzip_dir = os.path.join(base_dir, "CIFAR-10-C")

def download_cifar10c():
    """
    Download and extract the CIFAR-10-C dataset.
    """

    # Check if dataset already exists
    if os.path.exists(unzip_dir):
        print("CIFAR-10-C data already extracted")
        return

    os.makedirs(base_dir, exist_ok=True)

    # Download tar file if not exists
    if not os.path.exists(download_path):
        print("Downloading CIFAR-10-C data...")
        try:
            urllib.request.urlretrieve(download_url, download_path)
            print("Download complete")
        except Exception as e:
            print(f"Failed to download CIFAR-10-C: {e}")
            return
    else:
        print("CIFAR-10-C tar file already exists")

    # Extract tar file
    try:
        with tarfile.open(download_path, "r") as tar_ref:
            tar_ref.extractall(base_dir)
        print("Extraction complete")
    except Exception as e:
        print(f"Failed to extract CIFAR-10-C: {e}")

if __name__ == "__main__":
    download_cifar10c()
