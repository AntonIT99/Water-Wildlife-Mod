package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bala shark, Haibarbe, barbu requin. Silver minnow with black-edged fins, no shark at all. */
public class BalaShark extends WildFish
{
    public BalaShark(EntityType<? extends BalaShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BALA_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bala_shark.";
    }
}
