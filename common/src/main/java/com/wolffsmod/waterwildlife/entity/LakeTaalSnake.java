package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lake Taal Snake, Taalsee-Seeschlange, Serpent marin du lac Taal. */
public class LakeTaalSnake extends WildFish
{
    public LakeTaalSnake(EntityType<? extends LakeTaalSnake> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LAKE_TAAL_SNAKE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lake_taal_snake.";
    }
}
