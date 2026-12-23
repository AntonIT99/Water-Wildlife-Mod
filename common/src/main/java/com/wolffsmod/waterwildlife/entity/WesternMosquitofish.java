package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Western mosquitofish, Koboldkärpfling, gambusie. Released all over the world against mosquitoes. */
public class WesternMosquitofish extends WildFish
{
    public WesternMosquitofish(EntityType<? extends WesternMosquitofish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WESTERN_MOSQUITOFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.western_mosquitofish.";
    }
}
