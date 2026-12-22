"""Simple desktop window for HLC-H2 (encrypt or decrypt every image in a folder). Run: python3 hlc_h2_gui.py
The cipher itself is in hlc_h2.py; this file only handles the window and the files."""
import os
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import hlc_h2 as H

VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
KEY_NAME = "hlc_h2_key.json"


def ask_pwd(action):
    pwd = simpledialog.askstring("Password", f"Enter password to {action} (at least 12 characters):", show="*")
    if not pwd or len(pwd) < 12:
        messagebox.showerror("Password", "A password of at least 12 characters is required.")
        return None
    return pwd


def encrypt_folder():
    pwd = ask_pwd("encrypt images")
    folder = pwd and filedialog.askdirectory(title="Folder with the original images")
    if not folder:
        return
    key_dir = filedialog.askdirectory(title="Folder for the key file (keep it apart from the cipher images)")
    if not key_dir:
        return
    key, kpw = H.new_key(pwd)
    H.save_key(os.path.join(key_dir, KEY_NAME), key)
    files = [f for f in os.listdir(folder) if f.lower().endswith(VALID_EXT) and "_encrypted" not in f.lower()
             and "_decrypted" not in f.lower()]
    for f in files:
        stem = os.path.splitext(f)[0]
        H.encrypt_file(os.path.join(folder, f), os.path.join(folder, stem + "_Encrypted.png"), key, kpw)
    messagebox.showinfo("Done", f"Encrypted {len(files)} images. Keep {KEY_NAME} secret.")


def decrypt_folder():
    pwd = ask_pwd("decrypt images")
    folder = pwd and filedialog.askdirectory(title="Folder with the encrypted images")
    if not folder:
        return
    key_path = filedialog.askopenfilename(title="Key file", filetypes=[("HLC-H2 key", "*.json")])
    if not key_path:
        return
    key, cfg = H.load_key(key_path)
    kpw = H.password_key(pwd, key["salt"], cfg["pwd_kdf"])
    files = [f for f in os.listdir(folder) if f.lower().endswith("_encrypted.png")]
    failed = []
    for f in files:
        try:
            H.decrypt_file(os.path.join(folder, f), os.path.join(folder, f.replace("_Encrypted", "_Decrypted")), key, kpw, cfg)
        except H.AuthenticationError:
            failed.append(f)
    msg = f"Decrypted {len(files) - len(failed)} images."
    if failed:
        msg += "\nRejected (wrong password or key file, or modified image): " + ", ".join(failed)
    messagebox.showinfo("Done", msg)


if __name__ == "__main__":
    root = tk.Tk()
    root.title("HLC-H2 image cipher")
    root.geometry("480x300")
    ttk.Label(root, text="HLC-H2 image cipher", font=("Segoe UI", 16, "bold")).pack(pady=15)
    frame = ttk.Frame(root, padding=20)
    frame.pack()
    ttk.Button(frame, text="Encrypt Image Folder", width=40, command=encrypt_folder).pack(pady=10)
    ttk.Button(frame, text="Decrypt Image Folder", width=40, command=decrypt_folder).pack(pady=10)
    root.mainloop()
