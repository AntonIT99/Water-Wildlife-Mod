package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black sea bass, Schwarzer Sägebarsch, fanfre noir. Keeps to rocks and wrecks; females turn into males with a blue hump. */
public class BlackSeaBass extends WildFish
{
    public BlackSeaBass(EntityType<? extends BlackSeaBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_SEA_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_sea_bass.";
    }
}
