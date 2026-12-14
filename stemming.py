##STEMMING :
'''Stemming in NLP (Natural Language Processing) is the process of reducing words to their root or base form
 by removing prefixes or suffixes.
 Let us consider an example for understanding this,
 
 Original Word:                     Stemmed Word:
 
 Playing                            play
 
 Studied                            studi
 
 Connected                          connect
 
 HERE STUDIES BECOME STUDI THE SUFFIX IS DELTED AND DOES NOT FORM A MEANINGFULL WORD,
 THAT MEANS IT DOES NOT ALWAYS HAS TO FORM A MEANINGFULL ENGLISH WORD
 
 In layman terms, This stemming helps in removing the frontpart(prefix) or backpart(suffix) of the original word
 
 THERE ARE DIFFERENT TYPES OF STEMMING PROCESS THEY ARE AS FOLLOWS....'''
#1.PORTERSTEMMER



from nltk import PorterStemmer
#let us take a list of words
list_of_words = ["Eating", "Having", "Eats", "Plays", "Programming", "Writing", "History", "Ssitting"]
for word in list_of_words:
    print(f"{word}--------->{PorterStemmer().stem(word)}")

    ##OR IF THE FUNCTION PORTERSTEMMER() IS CONFUSING WE CAN GIVE A VARIABLE TO IT AS 
print("\n\n")
stemming = PorterStemmer()
for word in list_of_words:
    print(f"{word}--------->{stemming.stem(word)}")

#2. Regex_stemmer:
'''RegexStemmer (Regular Expression Stemmer) is a stemming technique in NLTK 
that uses regular expressions (patterns) to remove specified prefixes or suffixes from words.
Unlike Porter Stemmer, which follows predefined stemming rules, RegexStemmer allows us to define our own patterns.

Syntax: Regexpstemmer("thesuffix or prefix needed to be stemmed", "min length of the string")'''

from nltk import RegexpStemmer
stems = RegexpStemmer('ing$|es$|s$|sy$', 4)# USED FOR REMOVING THE SUFFIX
for word in list_of_words:
    print(f"{word}----->{stems.stem(word)}")

prefix_words = ["unhappy", "unkown", "universal"]
print("\n")

stemms2 = RegexpStemmer('^un', 4)#THIS METHOD HELPS IN REMOVING THE PREFIX
for pre in prefix_words:
    print(f"{pre}-------->{stemms2.stem(pre)}")
# WE CAN EVEN COMBINE BOTH THE PREFIX AND SUFFIX 
total = RegexpStemmer('^un|ing$|es$|s$|sy$', 4)
print("\n")
combine = prefix_words +list_of_words
for t in combine:
    print(f"{t}------>{total.stem(t)}")





#3.SNOWBALL STEMMER :
'''Snowball Stemmer is an improved stemming algorithm in NLTK, also known as the Porter2 Stemmer.
It reduces different forms of words to their common stem by removing prefixes and suffixes
 according to predefined rules.
It supports multiple languages, whereas the Porter Stemmer is primarily designed for English

Syntax : SnowballStemmer("language")'''

from nltk import SnowballStemmer
snow = SnowballStemmer("english")
for snowball in list_of_words:
    print(f"{snowball}-------->{snow.stem(snowball)}")