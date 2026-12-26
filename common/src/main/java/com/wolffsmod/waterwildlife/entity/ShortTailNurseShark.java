package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Short-tail Nurse Shark, Kurzschwanz-Ammenhai, Requin-nourrice à queue courte. */
public class ShortTailNurseShark extends WildFish
{
    public ShortTailNurseShark(EntityType<? extends ShortTailNurseShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHORT_TAIL_NURSE_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.short_tail_nurse_shark.";
    }
}
