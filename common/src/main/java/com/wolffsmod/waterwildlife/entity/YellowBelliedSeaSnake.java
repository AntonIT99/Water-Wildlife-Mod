package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellow-bellied sea snake, Plättchenseeschlange, serpent marin à ventre jaune. Never leaves the open sea. */
public class YellowBelliedSeaSnake extends WildFish
{
    public YellowBelliedSeaSnake(EntityType<? extends YellowBelliedSeaSnake> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOW_BELLIED_SEA_SNAKE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellow_bellied_sea_snake.";
    }
}
