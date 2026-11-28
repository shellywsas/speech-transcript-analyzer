# מנתח דיבור והערות למלל (Speech Transcript Analyzer)

תכנית Python קצרה שמקבלת הקלטת דיבור (ומלל קיים של השיחה, אם יש) ומחזירה את המלל עם הערות על:
- **טון** (אינטונציה, נימת דיבור, טון עולה/יורד/מהוסס/נרגש)
- **התמשכות דיבור** (רציפות, הפסקות, שתיקות, משיכת הברות)
- **קצב** (מהיר, איטי, שינויי קצב)

## התקנה מהירה

1. ודאו שמותקן Python 3.10 ומעלה.
2. התקינו את הספרייה הנדרשת:
   ```bash
   pip install -r requirements.txt
   ```
3. הגדירו מפתח API של Gemini (אפשר להוציא בחינם מ-[Google AI Studio](https://aistudio.google.com/apikey)):
   - **Windows (PowerShell):**
     ```powershell
     $env:GEMINI_API_KEY="המפתח_שלכם"
     ```
   - **Mac / Linux:**
     ```bash
     export GEMINI_API_KEY="המפתח_שלכם"
     ```

## שימוש

### מצב אינטראקטיבי (הכי פשוט)
הריצו ללא פרמטרים והתכנית תשאל אתכם מה הנתיבים:
```bash
python analyze_speech.py
```

### משורת הפקודה (CLI)
```bash
# המלל עם הערות משולבות בתוכו (ברירת מחדל)
python analyze_speech.py --audio recording.ogg --transcript transcript.txt --mode inline --output result.txt

# רשימת הערות נפרדת המתייחסת למלל
python analyze_speech.py --audio recording.mp3 --transcript transcript.txt --mode notes

# גם משולב וגם רשימת הערות מסודרת
python analyze_speech.py --audio recording.wav --transcript transcript.txt --mode both
```

> **טיפ:** אפשר גם להריץ בלי `--transcript`, ואז התכנית תתמלל את ההקלטה בעצמה ותוסיף את ההערות.

## דוגמה לפלט (`--mode inline`)

```text
[00:00-00:04 | קצב: בינוני | טון: רגוע וברור | התמשכות: דיבור רציף]
היוש, יש לי שאלה קטנה לגבי הפרויקט.

[00:05-00:09 | קצב: איטי יותר | טון: מהוסס, עולה בסוף | התמשכות: הפסקה של ~1.2 שנ' לפני]
אני לא לגמרי בטוחה אם זה הכיוון הנכון...
```
