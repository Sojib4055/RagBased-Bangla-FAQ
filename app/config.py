MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TOPICS_BN = ["শিক্ষা", "স্বাস্থ্য", "ভ্রমণ", "প্রযুক্তি", "খেলাধুলা"]
DIFFICULTIES_BN = ["সব", "সহজ", "মধ্যম", "কঠিন"]

# Similarity threshold for "no answer found"
SIMILARITY_THRESHOLD = 0.35

FAQ_PATH = "faq.json"

FALLBACK_BN = "দুঃখিত, আপনার প্রশ্নের সাথে সম্পর্কিত কোনো উত্তর খুঁজে পাওয়া যায়নি। টপিক পরিবর্তন করে বা অন্যভাবে প্রশ্ন করুন।"
