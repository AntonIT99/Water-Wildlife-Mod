package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Dusky grouper, Brauner Zackenbarsch, mérou brun. Keeps to its rocks, alone. */
public class DuskyGrouper extends WildFish
{
    public DuskyGrouper(EntityType<? extends DuskyGrouper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DUSKY_GROUPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.dusky_grouper.";
    }
}
