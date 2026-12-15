// Only lane zero mutates the circular list. The head is the next victim.
uint touch(uint key, inout uint head) {
    uint slot = get(p.y+key);
    bool miss = slot==0xffffffffu;
    if (miss) {
        slot = head;
        uint old = get(p.z+3+3*slot);
        if (old!=0xffffffffu) put(p.y+old,0xffffffffu);
        put(p.z+3+3*slot,key);
        put(p.y+key,slot);
    }
    uint node = p.z+1+3*slot;
    uint next = get(node+1);
    if (slot==head) head = next;
    else if (next!=head) {
        uint prev = get(node);
        uint tail = get(p.z+1+3*head);
        put(p.z+2+3*prev,next);
        put(p.z+1+3*next,prev);
        put(p.z+2+3*tail,slot);
        put(p.z+1+3*head,slot);
        put(node,tail);
        put(node+1,head);
    }
    return slot | (uint(miss)<<31);
}
