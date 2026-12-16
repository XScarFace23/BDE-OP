"""Label filtering used by the process tree compiler."""


def _is_relevant_label(task_name):
    terms = {"message", "task"}
    if task_name is None:
        return True
    # if task_name == None:
    #     return False
    if task_name == "":
        return False
    if task_name.isnumeric():
        return False
    if task_name.lower() in terms:
        return False
    if "Gateway" in task_name:
        return False
    # if task_name.startswith("Exclusive_Databased_Gateway") \
    #         or task_name.startswith("EventbasedGateway") \
    #         or task_name.startswith("ParallelGateway") \
    #         or task_name.startswith("InclusiveGateway"):
    #     return False
    if task_name.startswith("EventSubprocess") or task_name.startswith("Subprocess"):
        return False
    return True


def cleanse_tree(tree):
    '''
        remove irrelevant node (such as 'Gateway';'EventSubprocess',''. irrelevant label is definded in function '_is_relevant_label')
    '''
    valid_children = []
    for node in tree.children:
        if len(node.children) == 0:
            if _is_relevant_label(node.label):
                if node.label is not None:
                    node.label = ' '.join(node.label.split())  # remove space in activity names
                valid_children.append(node)
        else:
            cleanse_tree(node)
            if len(node.children) > 0:
                valid_children.append(node)
    tree.children = valid_children
