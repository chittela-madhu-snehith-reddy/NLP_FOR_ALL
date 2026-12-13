'''NLP IS ALSO KNOWN AS NATURAL LANGUAGE PROCESSING IT IS A BRANCH OF THE AI THAT HELPS IN DEALING WITH 
WORDS, SENTENCES AND PARAGRAPHS AND HELP IN PROCESSING THEM AND GENERATE THE DATA IN HUMAN UNDERSTANDABLE LANGUAGE

NLP IS USED IN PYTHON WITH THE HELP OF NLTK LIBRARY'''

#LET US INSTALL THE NLTK IN THE REQUIRED IDE WITH PIP INSTALL NLTK
# AFTER DOWNLOADING THE NLTK LIBRARY, IMPORT IT TO USE IT 

import nltk

corpus = '''Hello, this file helps you to learn the natural languge processing!
HOPE YOU UNDERSTAND EASILY. And also learn this propriely.'''
# FACT: CORPUS IN NLP MEANS A PARAGRAPH
nltk.download('punkt_tab')# THIS IS A SCRIPT THAT CONTAINS THE DATA FOR TOKENIZATION

# LET US TOKENIZE THE "CORPUS" WITH THE HELP OF NLTK LIBRARY
'''Tokenization is the process of breaking text into smaller,
meaningful units called tokens, which are essential for machines to understand and process human language.'''

# THERE ARE DIFFERENT TYPES OF TOKENISATION, HERE WE LEARN 1.PARAGRAPH TOKENIZATION AND 2. SENTENCE TOKENISATION
#1.PARAGRAPH TOKENIZATION 
from nltk.tokenize import sent_tokenize  ## this is a line used for tokenization, sent_tokenize helps in tokenizing para's
a = sent_tokenize(corpus)
print(a)

print("\n\n")

#2.word_tokenize:
from nltk.tokenize import word_tokenize
b = word_tokenize(corpus)
print(b)

# THERE ARE MULTIPLE OTHER TOKENIZATION TECHNIQUES FOR EVEN TOKENIZATION MINUTE DETAILS LIKE SYMBOLS OR PUNCTUATIONS
