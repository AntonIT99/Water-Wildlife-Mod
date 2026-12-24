package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Nassau grouper, Nassau-Zackenbarsch, mérou rayé. Once the most important catch of the Caribbean, now critically endangered. */
public class NassauGrouper extends WildFish
{
    public NassauGrouper(EntityType<? extends NassauGrouper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NASSAU_GROUPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.nassau_grouper.";
    }
}
