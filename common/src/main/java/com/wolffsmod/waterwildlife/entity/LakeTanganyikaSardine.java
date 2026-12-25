package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lake Tanganyika sardine, Tanganjikasee-Sardine, ndakala. Rises to the lamps of fishermen as kapenta. */
public class LakeTanganyikaSardine extends WildFish
{
    public LakeTanganyikaSardine(EntityType<? extends LakeTanganyikaSardine> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LAKE_TANGANYIKA_SARDINE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lake_tanganyika_sardine.";
    }
}
