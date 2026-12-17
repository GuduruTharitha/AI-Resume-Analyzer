from skill_matcher import analyze_skills

resume_skills = [
    "python",
    "java",
    "sql",
    "machine learning",
    "git"
]

job_skills = [
    "python",
    "sql",
    "machine learning",
    "docker",
    "aws"
]

result = analyze_skills(
    resume_skills,
    job_skills
)

print("Matched Skills:")
print(result["matched_skills"])

print("\nMissing Skills:")
print(result["missing_skills"])

print("\nAdditional Skills:")
print(result["additional_skills"])

print("\nSkill Match Percentage:")
print(f'{result["skill_percentage"]:.2f}%')