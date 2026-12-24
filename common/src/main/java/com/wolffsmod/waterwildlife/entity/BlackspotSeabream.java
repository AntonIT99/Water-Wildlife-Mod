package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blackspot seabream, Rote Fleckbrasse, dorade rose. A black spot on the shoulder and a huge eye. */
public class BlackspotSeabream extends WildFish
{
    public BlackspotSeabream(EntityType<? extends BlackspotSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACKSPOT_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blackspot_seabream.";
    }
}
