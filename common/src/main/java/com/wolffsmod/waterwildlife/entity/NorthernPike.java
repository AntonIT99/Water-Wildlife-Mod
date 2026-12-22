package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Northern pike, Hecht, brochet. Hangs still between water plants, alone. */
public class NorthernPike extends WildFish
{
    public NorthernPike(EntityType<? extends NorthernPike> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NORTHERN_PIKE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.northern_pike.";
    }
}
