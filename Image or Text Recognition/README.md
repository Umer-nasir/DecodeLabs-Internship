# Tech Stack Recommender

A smart career recommendation system that matches your technical skills with the best-fit job roles using Machine Learning and Natural Language Processing.

## 🎯 Overview

This project uses **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization and **cosine similarity** to analyze your skill set and recommend the most suitable tech career paths. Built as part of the DecodeLabs learning initiative.

## 🚀 Features

- **Skill-based matching**: Enter your technical skills and get personalized job role recommendations
- **Machine Learning powered**: Uses scikit-learn's TF-IDF vectorizer for intelligent text analysis
- **Similarity scoring**: Calculates match percentages using cosine similarity
- **Cold start protection**: Requires minimum 3 skills for accurate recommendations
- **Top-N recommendations**: Returns the top 3 best-matching career paths

## 📋 Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

## 🔧 Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install pandas scikit-learn
```

## 💻 Usage

Run the recommender system:

```bash
python recommender.py
```

When prompted, enter at least 3 skills separated by commas:

```
Enter at least 3 skills, separated by commas (e.g. Python, Cloud, Automation): Python, AWS, Docker
```

### Example Output

```
Based on your skills (Python, AWS, Docker), your top career matches are:

1. DevOps Engineer  —  85.3% match
2. Data Engineer  —  72.1% match
3. Cloud Architect  —  68.9% match
```

## 📊 Dataset

The system uses `raw_skills.csv` containing:
- **Job roles**: Data Scientist, DevOps Engineer, Backend Developer, etc.
- **Required skills**: Space-separated list of technical skills for each role

Current job roles included:
- Data Scientist
- DevOps Engineer
- Backend Developer
- Frontend Developer
- Cloud Architect
- Data Engineer
- Machine Learning Engineer
- System Administrator
- Full Stack Developer

## 🔍 How It Works

1. **Ingestion**: Converts user skills into a text profile
2. **Vectorization**: Uses TF-IDF to create numerical vectors from skills (user + all job roles)
3. **Scoring**: Calculates cosine similarity between user vector and job role vectors
4. **Sorting**: Ranks job roles by match score (0 to 1)
5. **Filtering**: Returns top 3 recommendations with percentage match

### Technical Details

- **TF-IDF**: Weighs the importance of each skill term
- **Cosine Similarity**: Measures the angle between skill vectors (0 = no match, 1 = perfect match)
- **Shared Vocabulary Space**: All vectorization happens together to ensure consistent comparison

## 📁 Project Structure

```
Project3/
├── recommender.py      # Main recommendation engine
├── raw_skills.csv      # Job roles and required skills dataset
└── README.md           # Project documentation
```

## 🎓 Learning Outcomes

This project demonstrates:
- Feature extraction using TF-IDF
- Similarity measurement with cosine distance
- Building recommendation systems
- Practical application of scikit-learn
- Data preprocessing with pandas

## 🛠️ Customization

### Adding More Job Roles

Edit `raw_skills.csv` and add new entries:
```csv
job_role,required_skills
Mobile Developer,Android iOS Swift Kotlin Flutter React Native
```

### Changing Number of Recommendations

Modify the `top_n` parameter in `main()`:
```python
results = get_top_recommendations(user_skills, df, top_n=5)
```

## 🤝 Contributing

Feel free to fork this project and add:
- More job roles and skills
- Additional matching algorithms
- UI/Web interface
- Skill gap analysis features

## 📝 License

This project is created for educational purposes as part of DecodeLabs.

## 👨‍💻 Author

Built with ❤️ by the DecodeLabs Team

---

**Happy Career Matching! 🎯**
