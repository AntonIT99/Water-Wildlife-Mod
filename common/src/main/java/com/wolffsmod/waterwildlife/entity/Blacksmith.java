package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blacksmith, Kalifornischer Mönchsfisch, chromis forgeron. Shoals above the reef by day, in holes at night. */
public class Blacksmith extends WildFish
{
    public Blacksmith(EntityType<? extends Blacksmith> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACKSMITH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blacksmith.";
    }
}
