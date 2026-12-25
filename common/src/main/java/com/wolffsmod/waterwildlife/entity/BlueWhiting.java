package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue whiting, Blauer Wittling, merlan bleu. One of the most abundant fish of the North Atlantic. */
public class BlueWhiting extends WildFish
{
    public BlueWhiting(EntityType<? extends BlueWhiting> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_WHITING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_whiting.";
    }
}
