"""Use normal ReChorus models with the author-aligned runner only for this round."""
import run_experiment as app
from paper_alignment_runner import PaperAlignmentRunner

if __name__=='__main__':
    app.CourseRunner=PaperAlignmentRunner
    app.main()
