package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Forkbeard, Dunkler Gabeldorsch, mostelle de roche. A dark relative of the cods that feels its way with forked threads. */
public class Forkbeard extends WildFish
{
    public Forkbeard(EntityType<? extends Forkbeard> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FORKBEARD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.forkbeard.";
    }
}
