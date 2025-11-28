import os
import json
import requests

# -----------------------------
# Hàm tải ảnh về thư mục
# -----------------------------
def download_image(url, folder, filename):
    os.makedirs(folder, exist_ok=True)
    try:
        img_data = requests.get(url, timeout=10).content
        with open(os.path.join(folder, filename), "wb") as handler:
            handler.write(img_data)
        print(f"✅ Downloaded: {filename}")
    except:
        print(f"❌ Failed: {url}")

# -----------------------------
# MAIN
# -----------------------------
def main(links_file, data_dir="data_food"):
    with open(links_file, "r", encoding="utf-8") as f:
        all_links = json.load(f)

    for food, links in all_links.items():
        print(f"\n⬇️ Downloading {food} ...")
        folder = os.path.join(data_dir, food.replace(" ", "_"))
        for i, url in enumerate(links):
            download_image(url, folder, f"{food}_{i}.jpg")

    print(f"\n📂 All images saved in {data_dir}/")


if __name__ == "__main__":
    # Thay file JSON đã crawl được
    links_file = "links/food_links_20250915_212545.json"
    main(links_file)
