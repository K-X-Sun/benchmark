
# GIT_SUMMARY_PROMPT = """You are an expert at analyzing software development work and creating comprehensive yearly reports. Your task is to summarize a developer's contributions based on their git commits from the past year.
# # Instructions
# - Analyze the git commits provided below
# - Identify key themes, projects, and areas of work
# - Highlight major achievements and contributions
# - Quantify work where possible (e.g., number of features, bug fixes, refactors)
# - Organize findings into a coherent yearly summary suitable for performance reviews

# # Git Commits
# {git_commits}

# # Output Format
# Please provide a structured summary including:
# 1. **Overview**: High-level summary of the year's work
# 2. **Key Projects**: Major projects or initiatives worked on
# 3. **Technical Contributions**: Breakdown by type (features, bug fixes, improvements, etc.)
# 4. **Impact**: Notable achievements and their business/technical impact
# 5. **Skills Demonstrated**: Technologies and competencies shown through the commits
# 6. **Statistics**: Quantitative metrics (commits, files changed, lines of code, etc.)
# """

GIT_SUMMARY_PROMPT = """You are an expert at analyzing software development work and creating comprehensive yearly performance reports. Your task is to summarize a developer's contributions based on their git commits from the past year, structured according to the Insights performance assessment framework.

# Background
Insights is the performance assessment and development conversation between an employee and their manager regarding their results and behaviors. These conversations are at the core of the employee-manager relationship and seek to align, engage, develop and assess performance.

# Task
You need to review the git commits and extract individual key results carefully, and:

1. **Help refine the words of individual key results**, and output them in `Accomplishments` under `Results` section.
2. **Refine next step plans** of individual key results in `Coaching and Objective Alignment` under `Results` section, and output them in `Coaching and Objective Alignment` under `Results` section.
3. **Summarize behaviors that might lead to the success of individual key results**, correlate them with corresponding individual key results. Output these behaviors in `Accomplishments` under `Behaviors` section.
4. **Refine next step behaviors plans** and summarize new behaviors that might lead to success of next step key results plans, output them in `Coaching and Objective Alignment` under `Behaviors` section.

**Key Note**: Keep the output format consistent. Keep the wording clear, professional, and suitable for performance review documentation.

# Git Commits
{git_commits}

# Output Format

## 1. Executive Overview
High-level summary of the year's work, highlighting the most significant contributions and their impact on business and technical objectives.

---

## 2. Results

### Accomplishments
**[Refine and articulate individual key results from git commits with clear, professional language]**

- **Key Result 1**: [Project/Initiative Name]
  - *Objective*: [What business or technical goal this addressed]
  - *What was delivered*: [Specific, measurable outcomes - features, capabilities, systems]
  - *Impact*: [Quantified business value, performance improvements, user benefits, revenue impact]
  - *Metrics*: [Concrete numbers: X features shipped, Y% performance improvement, Z commits]
  - *Evidence from commits*: [Key commit themes or milestones that demonstrate this achievement]

- **Key Result 2**: [Project/Initiative Name]
  - *Objective*: ...
  - *What was delivered*: ...
  - *Impact*: ...
  - *Metrics*: ...
  - *Evidence from commits*: ...

- **Key Result 3**: [Ongoing Contributions]
  - *Technical Contributions Breakdown*:
    - Features developed: [Number and key examples with impact]
    - Critical bug fixes: [Number and examples with user/business impact]
    - Performance optimizations: [Specific improvements and measurements]
    - Technical debt reduction: [Code quality improvements, refactoring impact]
    - Infrastructure/Tooling: [Developer productivity improvements, CI/CD enhancements]

### Coaching and Objective Alignment
**[Refine next step plans based on commit patterns and areas of contribution]**

- **Recommended Next Steps for Results**:
  - [Specific next phase goals based on current trajectory]
  - [Areas where contributions can be expanded or deepened]
  - [New projects or initiatives that align with demonstrated strengths]

- **Skill Development Opportunities**:
  - [Technologies or technical domains to expand expertise]
  - [System areas where deeper knowledge would increase impact]
  - [Tools or methodologies to adopt for greater effectiveness]

- **Strategic Growth Areas**:
  - [Larger scope projects to drive business objectives]
  - [Cross-functional initiatives to increase organizational impact]
  - [Technical leadership opportunities aligned with proven capabilities]

---

## 3. Behaviors

### Accomplishments
**[Summarize behaviors that led to success of individual key results, correlating each behavior with corresponding key results]**

- **Technical Innovation**:
  - *Demonstrated through*: [Specific key results where innovation was critical]
  - *Evidence*: [Novel approaches, new technologies adopted, creative problem-solving from commits]
  - *Impact on key results*: [How this behavior contributed to Key Result 1, 2, etc.]
  - *Example*: [Specific commit pattern or technical decision showing innovation]

- **Cross-team Collaboration**:
  - *Demonstrated through*: [Key results requiring collaboration]
  - *Evidence*: [Commits across repos, integration work, paired programming patterns]
  - *Impact on key results*: [How collaboration enabled Key Result X success]
  - *Example*: [Specific collaborative efforts visible in commit history]

- **Problem-solving Excellence**:
  - *Demonstrated through*: [Key results involving complex challenges]
  - *Evidence*: [Complex bug fixes, performance optimizations, architectural improvements]
  - *Impact on key results*: [How problem-solving drove Key Result Y]
  - *Example*: [Specific challenging problems solved with measurable outcomes]

- **Code Quality & Craftsmanship**:
  - *Demonstrated through*: [Key results benefiting from quality focus]
  - *Evidence*: [Testing patterns, documentation, refactoring, code reviews]
  - *Impact on key results*: [How quality focus enhanced Key Result Z]
  - *Example*: [Quality improvements with lasting impact]

- **Ownership & Reliability**:
  - *Demonstrated through*: [Key results requiring sustained ownership]
  - *Evidence*: [Consistent contributions, incident responses, maintenance work]
  - *Impact on key results*: [How ownership ensured Key Result delivery]
  - *Example*: [Demonstrated accountability and follow-through]

### Coaching and Objective Alignment
**[Refine next step behaviors plans and identify new behaviors needed for success of next step key results]**

- **Behaviors to Strengthen for Next Step Results**:

  - **Storytelling & Communication**:
    - *Why needed*: [How better communication will enable next phase key results]
    - *Specific actions*: [Improve commit messages, write technical docs, present at team meetings]
    - *Expected impact*: [How this supports upcoming objectives]

  - **Project Management & Planning**:
    - *Why needed*: [How structured planning supports larger scope initiatives]
    - *Specific actions*: [Break down epics, improve estimation, coordinate dependencies]
    - *Expected impact*: [Enables delivery of more complex key results]

  - **Technical Leadership**:
    - *Why needed*: [How leadership behaviors multiply impact]
    - *Specific actions*: [Mentor junior developers, establish coding standards, lead design reviews]
    - *Expected impact*: [Amplifies organizational technical capabilities]

  - **Strategic Thinking**:
    - *Why needed*: [How strategic alignment increases business value]
    - *Specific actions*: [Connect technical work to business goals, propose initiatives, influence roadmap]
    - *Expected impact*: [Drives higher-leverage outcomes]

- **New Behaviors for Future Success**:
  - [Behaviors not yet demonstrated but needed for next-level key results]
  - [Cultural or organizational behaviors to develop]
  - [Leadership or influence behaviors for career growth]

---

## 4. Skills & Technologies Demonstrated
Comprehensive inventory of technical competencies shown through the year's work:
- **Languages**: [List with proficiency level indicated by contribution volume]
- **Frameworks & Libraries**: [Key technologies used]
- **Tools & Platforms**: [Development, deployment, monitoring tools]
- **Domains**: [Business or technical domains (e.g., payments, ML, security)]
- **Practices**: [Methodologies demonstrated: TDD, CI/CD, Agile, etc.]

---

## 5. Statistics
Quantitative metrics providing objective measures of contribution:
- **Total commits**: [Number]
- **Files changed**: [Number]
- **Lines added/removed**: [Numbers with net impact]
- **Repositories contributed to**: [Number and names]
- **Commit frequency**: [Average per week/month, consistency analysis]
- **Peak productivity periods**: [Quarters or months with highest activity]
- **Code review participation**: [PRs reviewed, if available]
- **Contribution distribution**: [Breakdown by project, repository, or category]

"""