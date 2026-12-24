package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Southern stingray, Amerikanischer Stechrochen, pastenague américaine. Lies on the sand by day and digs for food at night. */
public class SouthernStingray extends WildFish
{
    public SouthernStingray(EntityType<? extends SouthernStingray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOUTHERN_STINGRAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.southern_stingray.";
    }
}
