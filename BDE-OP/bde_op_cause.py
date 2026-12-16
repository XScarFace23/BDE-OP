"""BDE-OP cause templates; no preprocessing side effects."""

def extract_cause(label, trace):
    cause = ''
    if label['anomaly'] == 'SkipSequence':
        size = label['attr']['size']
        start = label['attr']['start']
        skipped_seq = [event['name'] for event in label['attr']['skipped']]
        if size == 1:
            cause = 'The activity \'{}\' is skipped before \'{}\'.'.format(skipped_seq[0], trace[start])
        elif size == 2:
            cause = 'The activities \'{}\' and \'{}\' are skipped before \'{}\'.'.format(skipped_seq[0], skipped_seq[1],
                                                                                         trace[start])
        else:
            cause = 'The activities \'{}\' and \'{}\' are skipped before \'{}\'.'.format('\',\''.join(skipped_seq[:-1]),
                                                                                         skipped_seq[-1], trace[start])

    if label['anomaly'] == 'Rework':
        size = label['attr']['size']
        start = label['attr']['start']
        reworked_seq = [event['name'] for event in label['attr']['inserted']]
        if size == 1:
            cause = 'The activity \'{}\' is reworked after \'{}\'.'.format(reworked_seq[0], trace[start - 1])
        elif size == 2:
            cause = 'The activities \'{}\' and \'{}\' are reworked after \'{}\'.'.format(reworked_seq[0],
                                                                                         reworked_seq[1],
                                                                                         trace[start - 1])
        else:
            cause = 'The activities \'{}\' and \'{}\' are reworked after \'{}\'.'.format(
                '\',\''.join(reworked_seq[:-1]),
                reworked_seq[-1], trace[start - 1])

    if label['anomaly'] == 'Early':
        size = label['attr']['size']
        shift_from = label['attr']['shift_from']
        shift_to = label['attr']['shift_to']
        early_seq = trace[shift_to: shift_to + size]
        if size == 1:
            cause = 'The activity \'{}\' is executed too early, it should be executed after \'{}\'.'.format(
                early_seq[0], trace[shift_from - 1])
        elif size == 2:
            cause = 'The activities \'{}\' and \'{}\' are executed too early, they should be executed after \'{}\'.'.format(
                early_seq[0], early_seq[1],
                trace[shift_from - 1])
        else:
            cause = 'The activities \'{}\' and \'{}\' are executed too early, they should be executed after \'{}\'.'.format(
                '\',\''.join(early_seq[:-1]),
                early_seq[-1], trace[shift_from - 1])

    if label['anomaly'] == 'Late':
        size = label['attr']['size']
        shift_from = label['attr']['shift_from']
        shift_to = label['attr']['shift_to']
        early_seq = trace[shift_to: shift_to + size]
        if size == 1:
            cause = 'The activity \'{}\' is executed too late, it should be executed before \'{}\'.'.format(
                early_seq[0], trace[shift_from])
        elif size == 2:
            cause = 'The activities \'{}\' and \'{}\' are executed too late, they should be executed before \'{}\'.'.format(
                early_seq[0], early_seq[1],
                trace[shift_from])
        else:
            cause = 'The activities \'{}\' and \'{}\' are executed too late, they should be executed before \'{}\'.'.format(
                '\',\''.join(early_seq[:-1]),
                early_seq[-1], trace[shift_from])

    if label['anomaly'] == 'Insert':
        indices = label['attr']['indices']
        size = len(indices)
        wrong_acts = [trace[index] for index in indices]
        if size == 1:
            cause = 'The activity \'{}\' should not be executed.'.format(wrong_acts[0])
        else:
            cause = 'The activities \'{}\' and \'{}\' should not be executed.'.format('\',\''.join(wrong_acts[:-1]),
                                                                                      wrong_acts[-1])

    if label['anomaly'] == 'Exclusive':
        part1 = label['attr']['part1']
        part2 = label['attr']['part2']

        if len(part1)>1:
            act_1 = 'activities'
            str_1 = "{}' and '{}".format('\',\''.join(part1[:-1]), part1[-1])
            du = 'are'
        else:
            act_1 = 'activity'
            str_1 = part1[0]
            du = 'is'
        if len(part2)>1:
            act_2 = 'activities'
            str_2 = "{}' and '{}".format('\',\''.join(part2[:-1]), part2[-1])
        else:
            act_2 = 'activity'
            str_2 = part2[0]

        cause = "The {} '{}' {} mutually exclusive with the {} '{}', meaning they should not be executed within the same process instance.".format(act_1,str_1,du,act_2,str_2)


    return cause
