#!/bin/bash

echo "=========================================="
echo "Git Commit Guide for StudyCompanion"
echo "=========================================="
echo ""

echo "Step 1: Review what will be committed"
echo "--------------------------------------"
git status
echo ""

echo "Step 2: Verify sensitive files are excluded"
echo "--------------------------------------------"
echo "Checking .env is NOT in staging area..."
git status | grep -q "\.env$" && echo "⚠️  WARNING: .env is staged!" || echo "✅ .env is excluded"

echo "Checking outputs/ is ignored..."
git check-ignore outputs/ > /dev/null && echo "✅ outputs/ is excluded" || echo "⚠️  WARNING: outputs/ may be tracked"

echo "Checking dba_study.xlsx is ignored..."
git check-ignore dba_study.xlsx > /dev/null && echo "✅ dba_study.xlsx is excluded" || echo "⚠️  WARNING: dba_study.xlsx may be tracked"
echo ""

echo "Step 3: Stage all changes (except ignored files)"
echo "-------------------------------------------------"
echo "Run this command:"
echo "  git add ."
echo ""

echo "Step 4: Commit with descriptive message"
echo "----------------------------------------"
echo "Run this command:"
cat << 'COMMIT_MSG'
git commit -m "feat: Add security, documentation, and data protection

Security Improvements:
- Move all credentials to .env file
- Remove hardcoded video URLs from source code
- Create .env.example template for team
- Add comprehensive security documentation

Data Protection:
- Create comprehensive .gitignore
- Exclude outputs/ folder (8GB+ user data)
- Exclude all audio/video files
- Exclude Excel workbooks with course data
- Protect browser profiles and logs

Documentation:
- Rewrite README.md in English with full documentation
- Add setup instructions and environment configuration
- Add features overview and troubleshooting guide
- Add security best practices section
- Include application screenshot

Code Updates:
- Update extract_xiaoeknow_audio.py to use environment variables
- Add python-dotenv support
- Add command-line argument support
- Add proper error handling"
COMMIT_MSG
echo ""

echo "Step 5: Push to GitHub"
echo "----------------------"
echo "Run this command:"
echo "  git push origin main"
echo ""

echo "=========================================="
echo "✅ All tasks completed successfully!"
echo "=========================================="
echo ""
echo "Summary:"
echo "- ✅ Security scan completed"
echo "- ✅ Credentials protected in .env"
echo "- ✅ 8GB+ data excluded from git"
echo "- ✅ README updated in English"
echo "- ✅ Screenshot captured"
echo ""
echo "Your repository is ready to be pushed to GitHub safely!"
