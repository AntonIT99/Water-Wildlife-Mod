package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lake Malawi sardine, Malawisee-Sardine, usipa. The small fish on which half of Lake Malawi lives. */
public class LakeMalawiSardine extends WildFish
{
    public LakeMalawiSardine(EntityType<? extends LakeMalawiSardine> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LAKE_MALAWI_SARDINE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lake_malawi_sardine.";
    }
}
