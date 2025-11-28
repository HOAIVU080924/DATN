import os
import json
from datetime import datetime
from serpapi import GoogleSearch

# -----------------------------
# Danh sách 37 món ăn Việt Nam
# -----------------------------
food_classes = [
    "bánh cuốn", "mì quảng", "bánh tráng nướng", "bánh trung thu", "bánh tai heo", 
    "gỏi cuốn", "bánh giò", "bún mắm", "canh chua", "nem chua", "bún riêu", 
    "bánh da lợn", "bánh đúc", "bánh pía", "bánh canh", "bánh khọt", 
    "bánh bột lọc", "bánh căn", "cơm chiên", "bánh tiêu", "bún thịt nướng", 
    "bánh chưng", "bánh bò", "chả giò", "bún đậu mắm tôm", "bánh bèo", 
    "banh tét", "cao lầu", "cháo lòng", "cá kho tộ", "bún bò huế", 
    "phở", "cơm tấm", "hủ tiếu", "xôi xéo", "bánh mì", "bánh xèo"
]

# -----------------------------
# Hàm lấy link ảnh từ Google Images (SerpAPI)
# -----------------------------
def get_links(food_name, num_pages=1, api_key=None):
    links = []
    for page in range(num_pages):
        params = {
            "q": f"{food_name} vietnamese food",
            "tbm": "isch",
            "ijn": str(page),   # ijn = số trang
            "api_key": api_key
        }
        search = GoogleSearch(params)
        results = search.get_dict()

        images = results.get("images_results", [])
        for img in images:
            links.append(img["original"])

    return links

# -----------------------------
# MAIN
# -----------------------------
def main(api_key, num_pages):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_links = {}

    for food in food_classes:
        print(f"🔎 Crawling {food} ({num_pages} pages)...")
        links = get_links(food, num_pages=num_pages, api_key=api_key)
        all_links[food] = links
        print(f"   -> Collected {len(links)} links")

    os.makedirs("links", exist_ok=True)
    save_path = f"links/food_links_{timestamp}.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(all_links, f, indent=4, ensure_ascii=False)

    print(f"\n📂 Saved links to {save_path}")


if __name__ == "__main__":
    api_key = "10b7a264d7bf976165d5aff953e2257c9e8f8fbec90488fb45687b190d3f4da7"
    n = int(input("👉 Nhập số trang muốn lấy cho mỗi món ăn: "))
    main(api_key, n)
