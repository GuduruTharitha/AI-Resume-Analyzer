def analyze_skills(resume_skills, job_skills):

    resume_set = set(resume_skills)
    job_set = set(job_skills)

    matched_skills = sorted(resume_set & job_set)

    missing_skills = sorted(job_set - resume_set)

    additional_skills = sorted(resume_set - job_set)

    if job_set:

        skill_percentage = (
            len(matched_skills) / len(job_set)
        ) * 100

    else:

        skill_percentage = None

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "additional_skills": additional_skills,
        "skill_percentage": skill_percentage
    }