import os
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import cv2
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import hashlib
import qrcode
from PIL import Image
import warnings

warnings.filterwarnings('ignore')

# Web3 and blockchain imports
from web3 import Web3
import json

# Global encrypted DB (Final_DB) and blockchain state
Final_DB = {}

# Blockchain contract details (replace with your actual deployed contract)
POS_CONTRACT_ADDRESS = "0xYourProofOfStakeDeployedAddress"  # Update with your Ganache deployment
POS_JSON_PATH = "ProofOfStake.json"  # Path to your contract ABI
GANACHE_URL = "http://127.0.0.1:7545"

# Initialize Web3 connection
w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
if not w3.is_connected():
    raise ConnectionError(f"Could not connect to Ganache at {GANACHE_URL}")

# Load contract ABI
with open(POS_JSON_PATH, 'r') as f:
    contract_json = json.load(f)
    contract_abi = contract_json['abi']

# Create contract instance
pos_contract = w3.eth.contract(address=POS_CONTRACT_ADDRESS, abi=contract_abi)

# Use first Ganache account as default sender
w3.eth.default_account = w3.eth.accounts[0]


class Authentication:
    def __init__(self, data, num):
        self.data = data
        self.num = num
        self.key = get_random_bytes(16)

    def Registration(self):
        """Register user on blockchain and generate QR with credentials"""
        username = f"user_{self.num}"
        password = f"pass_{self.num}"
        pwd_hash = hashlib.sha256(password.encode()).hexdigest()

        # Encrypt the data row
        data_bytes = self.data.to_json().encode('utf-8')
        cipher = AES.new(self.key, AES.MODE_EAX)
        ciphertext, tag = cipher.encrypt_and_digest(data_bytes)
        encrypted_data = {
            'ciphertext': ciphertext.hex(),
            'tag': tag.hex(),
            'nonce': cipher.nonce.hex()
        }

        # Store encrypted data locally (Final_DB)
        Final_DB[username] = {
            'encrypted_data': encrypted_data,
            'key': self.key.hex(),
            'data': self.data
        }

        # Register on blockchain: call registerUser(username, pwd_hash)
        try:
            tx_hash = pos_contract.functions.registerUser(username, pwd_hash).transact({
                'from': w3.eth.default_account,
                'gas': 2000000,
                'gasPrice': w3.toWei('20', 'gwei')
            })
            # Wait for transaction receipt
            tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
            print(
                f"[REG] User {username} registered successfully on blockchain (tx: {tx_receipt.transactionHash.hex()})")
        except Exception as e:
            print(f"[REG] Failed to register {username} on blockchain: {str(e)}")
            return None

        # Create QR payload
        qr_payload = {
            'u': username,
            'p': password
        }

        # Generate QR code
        qr = qrcode.QRCode(version=1, box_size=10, border=5)
        qr.add_data(json.dumps(qr_payload))
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")

        qr_dir = "QR_Data/QRs"
        os.makedirs(qr_dir, exist_ok=True)
        qr_filename = f"{qr_dir}/user_{self.num}.png"
        img.save(qr_filename)

        return qr_filename

    def Login(self):
        """Verify credentials on blockchain and return decrypted data"""
        username = f"user_{self.num}"
        password = f"pass_{self.num}"
        pwd_hash = hashlib.sha256(password.encode()).hexdigest()

        # Verify on blockchain: call verifyUser(username, pwd_hash)
        try:
            is_valid = pos_contract.functions.verifyUser(username, pwd_hash).call()
            if not is_valid:
                print(f"[LOGIN] User {username} login failed (invalid credentials)")
                return None, False
        except Exception as e:
            print(f"[LOGIN] Blockchain call failed for {username}: {str(e)}")
            return None, False

        # If blockchain verification passes, decrypt data from Final_DB
        if username not in Final_DB:
            print(f"[LOGIN] User {username} not found in local DB")
            return None, False

        user_data = Final_DB[username]
        encrypted_data = user_data['encrypted_data']
        key = bytes.fromhex(user_data['key'])

        # Decrypt data
        try:
            cipher = AES.new(key, AES.MODE_EAX, nonce=bytes.fromhex(encrypted_data['nonce']))
            decrypted_data = cipher.decrypt_and_verify(
                bytes.fromhex(encrypted_data['ciphertext']),
                bytes.fromhex(encrypted_data['tag'])
            )
            decrypted_df = pd.read_json(decrypted_data.decode('utf-8'))
            print(f"[LOGIN] User {username} login successful")
            return decrypted_df, True
        except Exception as e:
            print(f"[LOGIN] Decryption failed for {username}: {str(e)}")
            return None, False



import os
import matplotlib.pyplot as plt
import numpy as np

def plot_and_save_windows(data_proc, window_size=8, save_root="Images", max_windows=50):
    """
    Plot NAB windows and save Normal / Abnormal windows separately
    """

    normal_dir = os.path.join(save_root, "Normal")
    abnormal_dir = os.path.join(save_root, "Abnormal")

    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(abnormal_dir, exist_ok=True)

    num_windows = len(data_proc) // window_size
    num_windows = min(num_windows, max_windows)  # safety limit

    for w in range(num_windows):
        start = w * window_size
        end = start + window_size

        window = data_proc.iloc[start:end]

        values = window['value_scaled'].values
        label = int(window['label'].max())  # OR rule

        # Plot
        plt.figure(figsize=(5, 3))
        plt.plot(range(window_size), values, marker='o')
        plt.xlabel("Time Step (Window of 8)")
        plt.ylabel("Scaled Value")

        if label == 0:
            plt.title("Normal Window (Label = 0)")
            save_path = os.path.join(normal_dir, f"window_{w}.png")
        else:
            plt.title("Abnormal Window (Label = 1)")
            save_path = os.path.join(abnormal_dir, f"window_{w}.png")

        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    print(f"Saved {num_windows} window plots in '{save_root}'")


def read_nab_data(root_folder, label_json_path):
    """Read NAB dataset from multiple files and merge with labels"""
    all_data = []

    # Read all data files
    for subdir, _, files in os.walk(root_folder):
        for file in files:
            if file.endswith('.csv'):
                filepath = os.path.join(subdir, file)
                df = pd.read_csv(filepath, names=['timestamp', 'value'])
                df['file'] = file
                all_data.append(df)

    data = pd.concat(all_data, ignore_index=True)
    data['timestamp'] = pd.to_datetime(data['timestamp'])

    # Read labels
    with open(label_json_path, 'r') as f:
        labels = json.load(f)

    # Add anomaly labels (simplified)
    data['label'] = 0
    for file, windows in labels.items():
        for window in windows:
            start, end = pd.to_datetime(window)
            mask = (data['timestamp'] >= start) & (data['timestamp'] <= end)
            data.loc[mask, 'label'] = 1

    return data.drop_duplicates()


def Read_data(DB):
    if DB == "NAB":
        root_folder = "Dataset/NAB/NAB-master/NAB-master/data"
        label_json_path = "Dataset/NAB/NAB-master/NAB-master/labels/combined_windows.json"
        data = read_nab_data(root_folder, label_json_path)

        # Preprocess: normalize values
        scaler = StandardScaler()
        data['value_scaled'] = scaler.fit_transform(data[['value']])
        data_proc = data[['timestamp', 'value_scaled', 'label']].drop_duplicates()
        y = data['label'].values

        WINDOW_SIZE = 8

        sel_features = []
        sel_labels = []

        # Use only first 100 rows (optional demo limit)
        data_proc = data_proc.iloc[:100]

        plot_and_save_windows(
            data_proc=data_proc,
            window_size=8,
            save_root="Images",
            max_windows=100
        )

        num_windows = len(data_proc) // WINDOW_SIZE

        for w in range(num_windows):
            start = w * WINDOW_SIZE
            end = start + WINDOW_SIZE

            window_df = data_proc.iloc[start:end].copy()

            window_label = int(window_df['label'].max())

            window_df['timestamp'] = window_df['timestamp'].astype(str)

            auth = Authentication(window_df, w)
            qr_filename = auth.Registration()

            # Decode QR only for demo indices (same logic)
            if w in [1, 6, 11]:  # window indices instead of row indices
                img = cv2.imread(qr_filename)
                detector = cv2.QRCodeDetector()
                data_qr, bbox, straight_qrcode = detector.detectAndDecode(img)

                if data_qr:
                    decrypted_df, status = auth.Login()
                    if status:
                        # Drop label column → features
                        features = decrypted_df.drop('label', axis=1).to_numpy().flatten()

                        sel_features.append(features)
                        sel_labels.append(window_label)

        # Save processed data
        os.makedirs("data_loader/NAB", exist_ok=True)
        np.save("data_loader/NAB/Features.npy", np.array(sel_features))
        np.save("data_loader/NAB/Labels.npy", np.array(sel_labels))

        print(f"NAB: Processed {len(sel_features)} authenticated features")

    elif DB == "KDD":
        kdd_path = "Dataset/KDD/kddcup.data_10_percent_corrected"
        columns = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
            'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
            'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
            'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
            'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
            'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
            'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
            'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label'
        ]

        data = pd.read_csv(kdd_path, names=columns)

        # Preprocess KDD
        label_enc = LabelEncoder()
        data['label'] = label_enc.fit_transform(data['label'])
        y = data['label'].values

        # Encode categorical columns
        cat_cols = ['protocol_type', 'service', 'flag']
        for col in cat_cols:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))

        # Select features (exclude label)
        feature_cols = [col for col in columns if col != 'label']
        data_proc = data[feature_cols]

        # Scale numeric features
        scaler = StandardScaler()
        data_proc[data_proc.columns] = scaler.fit_transform(data_proc)

        # Authentication pipeline for first 100 rows
        sel_features = []
        sel_labels = []

        for i in range(min(100, len(data_proc))):
            row = data_proc.iloc[i:i + 1]

            auth = Authentication(row, i)
            qr_filename = auth.Registration()

            # Test login for random 3 indices
            if i in [10, 50, 90]:
                img = cv2.imread(qr_filename)
                detector = cv2.QRCodeDetector()
                data_qr, bbox, straight_qrcode = detector.detectAndDecode(img)

                if data_qr:
                    qr_data = json.loads(data_qr)
                    decrypted_row, status = auth.Login()
                    if status:
                        sel_features.append(decrypted_row.to_numpy().flatten())
                        sel_labels.append(y[i])

        # Save processed data
        os.makedirs("data_loader/KDD", exist_ok=True)
        np.save("data_loader/KDD/Features.npy", np.array(sel_features))
        np.save("data_loader/KDD/Labels.npy", np.array(sel_labels))

        print(f"KDD: Processed {len(sel_features)} authenticated features")

    else:
        raise ValueError(f"Unsupported DB: {DB}")


# Usage
# if __name__ == "__main__":
#     Read_data("NAB")
#     Read_data("KDD")
