package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Asian arowana, Asiatischer Gabelbart, arowana asiatique. The dragon fish of dark forest rivers. */
public class AsianArowana extends WildFish
{
    public AsianArowana(EntityType<? extends AsianArowana> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ASIAN_AROWANA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.asian_arowana.";
    }
}
