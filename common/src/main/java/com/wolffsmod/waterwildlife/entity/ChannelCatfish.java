package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Channel catfish, Getüpfelter Gabelwels, barbue de rivière. Finds its food on the ground by taste. */
public class ChannelCatfish extends WildFish
{
    public ChannelCatfish(EntityType<? extends ChannelCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHANNEL_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.channel_catfish.";
    }
}
