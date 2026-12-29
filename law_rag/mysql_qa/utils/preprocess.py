# 加载停用词表，对文本分词并过滤停用词
import os
import jieba


def get_stopwords():
    file_path = os.path.join(os.path.dirname(__file__), '../data/cn_stopwords.txt')
    with open(file_path, 'r', encoding='utf-8') as f:
        return set([word.strip() for word in f.readlines()])


STOPWORDS = get_stopwords()


def preprocess_text(text):
    tokens = jieba.lcut(text.lower())
    return [token for token in tokens if token not in STOPWORDS and token.strip()]


if __name__ == '__main__':
    print(preprocess_text("正当防卫的构成要件有哪些？"))
