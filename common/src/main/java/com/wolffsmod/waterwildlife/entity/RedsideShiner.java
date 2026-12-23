package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Redside shiner, méné rose. The common shoaling minnow of the rivers and lakes west of the Rocky Mountains. */
public class RedsideShiner extends WildFish
{
    public RedsideShiner(EntityType<? extends RedsideShiner> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.REDSIDE_SHINER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.redside_shiner.";
    }
}
