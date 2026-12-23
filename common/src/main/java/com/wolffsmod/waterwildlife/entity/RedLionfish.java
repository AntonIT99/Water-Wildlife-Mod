package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red lionfish, Pazifischer Rotfeuerfisch, rascasse volante. Hangs still, then swallows what comes too near. */
public class RedLionfish extends WildFish
{
    public RedLionfish(EntityType<? extends RedLionfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_LIONFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_lionfish.";
    }
}
