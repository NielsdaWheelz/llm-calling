# claude files-only rewind can overstate native success

pinned claude code 2.1.334 can report `canRewind: true` and `skippedLinks: 0` when one tracked restore succeeds and another fails. the sdk omits failed paths. a fresh checkpoint preview can also omit a path if its backup is gone and the working file is empty.

the combined-action red reproduced both omissions with two disposable edits and a withheld backup for the empty file. the same native result is accepted by the files-only control. that public variant's failure path was unrun in this slice.

close after a files-only public check with one successful restore and one withheld backup reports the partial result while preserving the conversation and draft.
